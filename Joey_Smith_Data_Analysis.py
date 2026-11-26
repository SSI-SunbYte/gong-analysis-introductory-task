# %%
import numpy as np                      #General package for maths things
import matplotlib.pyplot as plt         #Using matplotlib.pyplot for plotting graphs
import matplotlib.image as mpimg        #Using matplotlib.image to plot images
import glob                             #glob is used to sort files
import os                               #os.path.join used later to join file type to the filepath

# %%
file_directory = "C:/Users/joeyc/OneDrive/Documents/Uni Stuff/SunbYte/Introductory Task/GONG Images" #Defining the folder which contains all the GONG Images

# %%
#Function to load and add all the images to an array
def open_files(filepath, image_resolution=2048): #Takes inputs filepath and image_resolution - if no value is provided for the latter it defaults to 2048 pixels square
  original_files = glob.glob(os.path.join(filepath, "*.jp2")) #Finding all files in the filepath that are .jp2 files
  num_images = len(original_files) #Counting the number of files in 'original_files'
  print(f"Number of images = {num_images}") #Checking the correct amount of images have been loaded in

  image_files = np.empty((num_images, image_resolution, image_resolution)) #Creating an empty array with length 'num_images', where each element has dimensions (image_resolution x image_resolution)
  
  for i, image in enumerate(original_files): #Iterate over each image
    current_image = mpimg.imread(image) #Creates an image from the array
    image_files[i] = current_image #Adds the current image to its respective location in image_files
  
  return image_files

loaded_images = open_files(file_directory) #Using the function for the files in file_directory

# %%
#Function to create the three datasets used for plotting the images
def creating_datasets(images, centre=None, ring_width=1, image_resolution=2048): #Defaults to: calculating the centre assuming the disc is central, ring_width of 1 pixel, image_resolution of 2048 pixels
  average_image = images.mean(axis = 0) #Creating average image
  all_images = np.concatenate((average_image[np.newaxis, :, :], images)) #Adding an extra dimension to the 2d array so that it can be concatenated to images

  if centre is None:
        x_centre, y_centre = image_resolution // 2, image_resolution // 2 #If no centre is specified, calculate it by assuming the disc is centred in the frame
  else:
        x_centre, y_centre = centre

  #Generate pixel coordinates and compute radial distances from the center
  y, x = np.indices((image_resolution, image_resolution)) #Create numpy arrays for the y and x position of each pixel
  r = np.sqrt((x - x_centre)**2 + (y - y_centre)**2) #Calculate radial distance from centre for each pixel

  r_flattened = r.ravel() #Convert 2d array into 1d array for easier use with the mask

  max_radius = image_resolution/2 #Defining the maximum radius as the resolution of the image divided by 2
  
  rings = np.arange(0, max_radius + ring_width, ring_width) #Define the radius of the different rings 
  ring_centres = rings[:-1] + ring_width / 2 #Calculate the midpoint of each ring which is being averaged
  num_rings = len(rings) - 1 #'rings' provides the boundaries of the rings, but want the number (classic fencepost error)

  all_profiles = np.empty((len(all_images), num_rings)) #Create an empty numpy array with correct size to quickly add the profiles

  for j,image in enumerate(all_images): #Iterate over all images
    img_flattened = image.ravel() #Convert 2d array into 1d array for easier use with the mask
    intensity_profile = [] #Creating an empty list to append the average intensity of each ring for the current image
    
    for i in range(num_rings):
        mask = (r_flattened >= rings[i]) & (r_flattened < rings[i+1]) #Create a mask which covers the area of each ring
        if np.any(mask): #Proceeds if there are pixels within the ring
            intensity_profile.append(np.mean(img_flattened[mask])) #Average and append values to 'intensity_profile'
        else:
            intensity_profile.append(np.nan) #Appends nan values where there are no pixels (e.g outside the image, needed because of the ceiling function used for 'max_radius)

    intensity_profile = np.array(intensity_profile) #Converting list into numpy array
    all_profiles[j] = intensity_profile #Inserting the current intensity profile into 'all_profiles' with position j, the first profile is that of the average image
  
  return average_image, ring_centres, all_profiles #When the function is called it returns 3 arrays

# %%
average_image, ring_centres, all_profiles = creating_datasets(loaded_images) 

# %%
def plotting_graphs(average_image, ring_centres, all_profiles):
    #Plotting the average image
    plt.figure(figsize = (6,5))
    plt.imshow(average_image, cmap = 'grey', origin = 'lower') #origin = 'lower' puts the zeroes on both axes in the bottom left corner
    plt.xlabel("x (Pixels)")
    plt.ylabel("y (Pixels)")
    plt.title("Average Image of the Sun")
    plt.savefig("Joey_Smith_Average_Image.png")
    plt.show()

    #Plotting the average image's centre-to-limb variations
    plt.figure(figsize = (7, 5))
    plt.plot(ring_centres, all_profiles[0], color = "darkorange", linewidth = 2, label = "Average Profile") #Plotting the ring centres against the average intensity profile
    plt.xlabel("Distance from Centre (pixels)")
    plt.ylabel("Average Intensity (Arbitrary Units)")
    plt.title("Centre-to-Limb Variation for Average Image")
    plt.grid(alpha = 0.4) #Adding a grid with opacity of 0.4
    plt.legend()
    plt.savefig("Joey_Smith_clv_avg.png")
    plt.show()

    #Plotting 3d image of all centre-to-limb variations
    num_individual_images = all_profiles.shape[0] - 1 #Number of profiles needed for the 3d plot is 1 less than in test_profiles because the first is for the average image
    x_indices = ring_centres #The values used on the x-axis are the ring_centres
    y_indices = np.arange(num_individual_images) #
    X, Y = np.meshgrid(x_indices, y_indices) #np.meshgrid creates two matrices which contain the x and y coordinates of each pixel respectively

    fig = plt.figure(figsize=(10, 7))
    ax = plt.axes(projection='3d')

    surface = ax.plot_surface(X, Y, all_profiles[1:], cmap='turbo') #Plotting the 3d surface with colour map 'turbo' seems to provide good clarity

    ax.set_title('Center-to-Limb Variations Over Time (All Images)', fontsize=14)
    ax.set_xlabel('Distance from Center (pixels)', fontsize=11)
    ax.set_ylabel('Image Index', fontsize=11)
    ax.set_zlabel('Average Intensity (Arbitrary Units)', fontsize=11)
    fig.colorbar(surface, shrink=0.6, aspect=10, pad = 0.1) #Adding a colour bar, 'pad' adds spacing between the 3d plot and the colour bar
    plt.savefig("Joey_Smith_clv_3d.png")

    plt.show()

# %%
plotting_graphs(average_image, ring_centres, all_profiles)


